@echo off
chcp 65001 >nul
title HaUI Deep Learning - Demo Dieu Khien O To (CNN + DNN)
cd /d "%~dp0"

echo ============================================================================
echo   DU AN DEEP LEARNING - TRUONG DAI HOC CONG NGHIEP HA NOI (HaUI)
echo   Xu ly hinh anh dieu khien o to tu hanh bang mang CNN ket hop DNN
echo ============================================================================
echo.

REM Kiem tra Python
where python >nul 2>&1
if errorlevel 1 (
    echo [LOI] Khong tim thay Python trong PATH! Hay cai dat Python truoc.
    pause
    exit /b 1
)

REM Neu chua co model da huan luyen thi tu dong chay nhanh 1 lan
if not exist "outputs\checkpoints\best_model.pt" (
    echo [THONG BAO] Chua tim thay model best_model.pt. Dang tu dong khoi tao du lieu va huan luyen...
    python main.py --mode all --synthetic --epochs 15
    if errorlevel 1 (
        echo [LOI] Qua trinh khoi tao model gap su co.
        pause
        exit /b 1
    )
)

echo [INFO] Dang khoi dong giao dien Web Demo (Streamlit)...
echo [INFO] Trinh duyet se tu dong mo tai: http://localhost:8501
echo [INFO] De tat chuong trinh, hay dong cua so nay hoac nhan Ctrl + C.
echo.

python -m streamlit run app/streamlit_app.py --server.headless false --browser.gatherUsageStats false

if errorlevel 1 (
    echo.
    echo [LOI] Khong the khoi dong Streamlit. Kiem tra lai thu vien bang: python -m pip install -r requirements.txt
    pause
)
