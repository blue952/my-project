#!/usr/bin/env python3
"""
RAG系统并发压力测试脚本
用法：python rag_concurrency_test.py
"""

import requests
import time
import concurrent.futures
import statistics
from datetime import datetime

# ========== 配置区域 ==========
API_BASE = "http://localhost:8000/api"   # 后端API地址
USERNAME = "admin"                     # 测试账号用户名
PASSWORD = "admin123"                      # 测试账号密码
QUESTION = "气虚证有什么症状？"           # 测试问题
CONCURRENT_USERS = [5, 10, 20]            # 要测试的并发用户数列表
# ==============================

def get_token():
    """登录获取JWT token"""
    resp = requests.post(f"{API_BASE}/token", data={"username": USERNAME, "password": PASSWORD})
    if resp.status_code == 200:
        return resp.json()["access_token"]
    else:
        raise Exception(f"登录失败: {resp.text}")

def call_rag_api(token, question):
    """单次RAG API调用，返回响应时间（秒）"""
    headers = {"Authorization": f"Bearer {token}"}
    start = time.time()
    try:
        resp = requests.post(f"{API_BASE}/consult", data={"question": question}, headers=headers, timeout=120)
        elapsed = time.time() - start
        if resp.status_code == 200:
            return {"success": True, "elapsed": elapsed}
        else:
            return {"success": False, "elapsed": elapsed, "error": resp.text}
    except Exception as e:
        elapsed = time.time() - start
        return {"success": False, "elapsed": elapsed, "error": str(e)}

def run_concurrent_test(concurrent_num, token, question):
    """并发测试指定数量的用户"""
    print(f"\n=== 开始测试并发用户数: {concurrent_num} ===")
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrent_num) as executor:
        futures = [executor.submit(call_rag_api, token, question) for _ in range(concurrent_num)]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
    
    # 统计结果
    success_results = [r for r in results if r["success"]]
    fail_results = [r for r in results if not r["success"]]
    success_count = len(success_results)
    fail_count = len(fail_results)
    success_rate = success_count / concurrent_num * 100
    
    if success_count > 0:
        times = [r["elapsed"] for r in success_results]
        avg_time = statistics.mean(times)
        max_time = max(times)
        min_time = min(times)
        std_time = statistics.stdev(times) if len(times) > 1 else 0
    else:
        avg_time = max_time = min_time = std_time = 0
    
    print(f"成功率: {success_rate:.1f}% ({success_count}/{concurrent_num})")
    print(f"成功请求响应时间: 平均={avg_time:.2f}s, 最大={max_time:.2f}s, 最小={min_time:.2f}s, 标准差={std_time:.2f}s")
    if fail_count > 0:
        print(f"失败示例: {fail_results[0].get('error', '未知错误')}")
    
    # 可选：记录到文件
    with open("concurrency_test_result.txt", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat()} | 并发数={concurrent_num} | 成功率={success_rate:.1f}% | 平均响应={avg_time:.2f}s | 最大={max_time:.2f}s\n")
    
    return {
        "concurrent": concurrent_num,
        "success_rate": success_rate,
        "avg_time": avg_time,
        "max_time": max_time,
        "min_time": min_time,
        "std_time": std_time,
        "fail_count": fail_count
    }

def main():
    print("RAG系统并发压力测试")
    print("====================")
    
    # 获取token（所有并发请求共用同一个token，模拟已登录用户）
    try:
        token = get_token()
        print(f"登录成功，token: {token[:20]}...")
    except Exception as e:
        print(f"登录失败: {e}")
        return
    
    # 预热请求（避免首次加载影响）
    print("预热请求中...")
    call_rag_api(token, QUESTION)
    time.sleep(2)
    
    # 执行各组并发测试
    all_results = []
    for num in CONCURRENT_USERS:
        result = run_concurrent_test(num, token, QUESTION)
        all_results.append(result)
        time.sleep(3)  # 每组测试之间休息，避免网络拥堵
    
    # 汇总输出表格
    print("\n\n========== 测试结果汇总 ==========")
    print(f"{'并发数':<8} {'成功率(%)':<12} {'平均响应(s)':<12} {'最大响应(s)':<12} {'最小响应(s)':<12}")
    for r in all_results:
        print(f"{r['concurrent']:<8} {r['success_rate']:<12.1f} {r['avg_time']:<12.2f} {r['max_time']:<12.2f} {r['min_time']:<12.2f}")
    
    # 生成Markdown表格（可直接粘贴到论文）
    print("\n\n生成的表格（Markdown格式，可粘贴到论文）：")
    print("| 并发用户数 | 平均响应时间（秒） | 最大响应时间（秒） | 最小响应时间（秒） | 成功率（%） |")
    print("|------------|-------------------|-------------------|-------------------|-------------|")
    for r in all_results:
        print(f"| {r['concurrent']} | {r['avg_time']:.1f} | {r['max_time']:.1f} | {r['min_time']:.1f} | {r['success_rate']:.1f}% |")

if __name__ == "__main__":
    main()