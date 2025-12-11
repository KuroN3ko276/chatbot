#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
File: tinh_tong.py
Mô tả: Tính tổng các số từ 1 đến 100
"""

def tinh_tong_1_den_100():
    """
    Tính tổng các số từ 1 đến 100 bằng nhiều cách khác nhau
    """
    print("=== TÍNH TỔNG TỪ 1 ĐẾN 100 ===\n")
    
    # Cách 1: Sử dụng vòng lặp for
    tong_for = 0
    for i in range(1, 101):
        tong_for += i
    print(f"Cách 1 - Sử dụng vòng lặp for: {tong_for}")
    
    # Cách 2: Sử dụng công thức toán học n*(n+1)/2
    n = 100
    tong_cong_thuc = n * (n + 1) // 2
    print(f"Cách 2 - Sử dụng công thức n*(n+1)/2: {tong_cong_thuc}")
    
    # Cách 3: Sử dụng hàm sum() với range()
    tong_sum = sum(range(1, 101))
    print(f"Cách 3 - Sử dụng hàm sum(): {tong_sum}")
    
    # Cách 4: Sử dụng vòng lặp while
    tong_while = 0
    i = 1
    while i <= 100:
        tong_while += i
        i += 1
    print(f"Cách 4 - Sử dụng vòng lặp while: {tong_while}")
    
    print(f"\n✅ Kết quả: Tổng các số từ 1 đến 100 = {tong_for}")
    return tong_for

def tinh_tong_tu_a_den_b(a, b):
    """
    Tính tổng các số từ a đến b
    
    Args:
        a (int): Số bắt đầu
        b (int): Số kết thúc
    
    Returns:
        int: Tổng các số từ a đến b
    """
    if a > b:
        a, b = b, a  # Hoán đổi nếu a > b
    
    tong = sum(range(a, b + 1))
    print(f"Tổng các số từ {a} đến {b} = {tong}")
    return tong

if __name__ == "__main__":
    # Tính tổng từ 1 đến 100
    tinh_tong_1_den_100()
    
    print("\n" + "="*50)
    
    # Ví dụ tính tổng với khoảng khác
    print("\n=== VÍ DỤ KHÁC ===")
    tinh_tong_tu_a_den_b(1, 10)
    tinh_tong_tu_a_den_b(5, 15)
    tinh_tong_tu_a_den_b(50, 60)