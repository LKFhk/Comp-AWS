@echo off
chcp 65001 >nul
title MarketIQ AI Platform Launcher
color 0A

echo.
echo    #########################################################################
echo    ##                                                                     ##
echo    ##    ###   ### ##### ###### ##  ## ####### ######## ## #######        ##
echo    ##    #### #### ## ## ##  ## ## ##  ##         ##    ## ##   ##        ##
echo    ##    ## ### ## ##### ###### #####  #####      ##    ## ##   ##        ##
echo    ##    ##  #  ## ## ## ## ##  ## ##  ##         ##    ## ##  ##         ##
echo    ##    ##     ## ## ## ##  ## ##  ## #######    ##    ## ##### #        ##
echo    ##                                                                     ##
echo    ##              AI-POWERED MARKET INTELLIGENCE                         ##
echo    ##                                                                     ##
echo    #########################################################################
echo.
echo ================================================================================
echo.

:MENU
echo  [1] Demo Mode     - Simulated AI (No AWS required)
echo  [2] Agentic Mode  - AI Agents (AWS Bedrock)
echo  [3] Exit
echo.
set /p choice="Select mode (1-3): "

if "%choice%"=="1" goto DEMO_MODE
if "%choice%"=="2" goto REAL_MODE  
if "%choice%"=="3" goto EXIT
goto MENU

:DEMO_MODE
echo.
echo Starting MarketIQ Demo Mode...
echo ================================================================================
echo  - Installing dependencies...
echo  - Backend service with AI business logic
echo  - ML service for REAL model training (scikit-learn)
echo  - Frontend server on http://localhost:8000
echo  - Fast-forward simulation active
echo  - CSV UPLOAD available in Predictions Hub!
echo ================================================================================
echo.

echo Installing Python dependencies...
cd backend
pip install -r requirements.txt >nul 2>&1
cd ..
if %errorlevel% neq 0 (
    echo Warning: Could not install dependencies. Continuing anyway...
)

echo Processing CSV data to JSON...
python backend\process_data.py >nul 2>&1

echo Starting MarketIQ backend service...
start "MarketIQ Backend" cmd /k "python backend\demo_service.py"
timeout /t 2 /nobreak >nul

echo Starting ML service for Predictions Hub...
start "MarketIQ ML Service" cmd /k "python backend\ml_service.py"
timeout /t 2 /nobreak >nul

echo Starting frontend server...
start "MarketIQ Server" cmd /k "python scripts\run-server.py --port 8000 --no-browser"
timeout /t 3 /nobreak >nul
start "" "http://localhost:8000/demos/index.html"
goto END

:REAL_MODE
echo.
echo Starting Agentic Mode (AWS Bedrock + Multi-Agent System)...
echo ================================================================================
echo  - Backend server with AWS Bedrock integration
echo  - Multi-Agent AI System with 5 specialized agents:
echo    * Market Analysis Agent - Market Research ^& Competitor Analysis
echo    * Competitor Analysis Agent - Competitive Intelligence ^& Positioning
echo    * Pricing Strategy Agent - Dynamic Pricing ^& Revenue Optimization
echo    * Risk Assessment Agent - Risk Analysis ^& Scenario Planning
echo    * Customer Behavior Agent - Consumer Psychology ^& Purchasing Patterns
echo  - ML service for REAL model training (scikit-learn)
echo  - Agentic AI collaboration with LLM reasoning
echo  - CSV UPLOAD available in Predictions Hub!
echo  - Requires AWS credentials and optionally web search API keys
echo ================================================================================
echo.

echo Checking AWS credentials...
aws sts get-caller-identity >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: AWS credentials not configured
    echo Please run: aws configure
    pause
    goto MENU
)

echo Installing dependencies...
cd backend
pip install -r requirements.txt >nul 2>&1
cd ..

echo Starting MarketIQ AI backend services...
start "MarketIQ AI Backend" cmd /k "cd backend && python start_real_ai.py"
timeout /t 3 /nobreak >nul

echo Starting Multi-Agent AI System...
start "MarketIQ Agent System" cmd /k "python backend\agent_service.py"
timeout /t 3 /nobreak >nul

echo Starting ML service for Predictions Hub...
start "MarketIQ ML Service" cmd /k "python backend\ml_service.py"
timeout /t 2 /nobreak >nul

echo Starting frontend...
start "MarketIQ Server" cmd /k "python scripts\run-server.py --port 8000 --no-browser"
timeout /t 3 /nobreak >nul
start "" "http://localhost:8000/demos/index.html"
goto END

:END
echo.
echo MarketIQ AI launched successfully!
echo.
echo Services Running:
echo  - Frontend: http://localhost:8000/demos/index.html?mode=real
echo  - Backend API: http://localhost:5000
echo  - Agent System: http://localhost:5002 (5 AI AGENTS WITH AWS BEDROCK)
echo  - ML Service: http://localhost:5001 (ACTUAL ML TRAINING!)
echo.
echo AGENTIC MODE FEATURES (require AWS for real AI mode):
echo  - 5 AI Agents using AWS Bedrock Claude 3 Sonnet
echo  - Real-time agent collaboration and consensus building
echo  - Web search integration for live market data
echo  - Multi-agent business intelligence analysis
echo  - CSV upload for real ML model training
echo.
echo CSV UPLOAD INSTRUCTIONS:
echo  1. Go to Predictions Hub tab
echo  2. Upload hong_kong_sme_sample.csv (or your own CSV)
echo  3. Click "Train ML Models"
echo  4. Get predictions from trained models!
echo.
echo Tips:
echo  - Demo Mode: Simulated AI + Actual ML traning + ML models
echo  - Agentic AI Mode: AWS Bedrock Agents + ML traning + ML models
echo  - Frontend URL includes ?mode=real for Agentic features (require aws or else simulated/blank!)
echo  - Sample file: hong_kong_sme_sample.csv (in root folder)
echo  - Press Ctrl+C in server windows to stop
echo.
pause
goto MENU

:EXIT
echo.
echo Goodbye!
timeout /t 2 /nobreak >nul
exit